program reference_dummy_uncertainty_driver
 use sklearn,only:dp,dummy_regressor,csr_matrix,csr_from_dense,csr_from_arrays,pipeline,function_transformer, &
 frozen_estimator,iterative_imputer
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf
 implicit none
 type(dummy_regressor),target::reg
 type(pipeline),target::chain
 type(pipeline)::inner
 type(function_transformer)::sparsify
 type(frozen_estimator)::frozen
 type(iterative_imputer)::imputer
 type(csr_matrix)::stored
 real(dp),allocatable::x(:,:),y(:,:),w(:),query(:,:),mean(:,:),std(:,:),vec(:),z(:,:),a(:,:),b(:,:),oldx(:,:),oldy(:)
 integer::section,kind,outputs,rank,weighted,train_storage,query_storage,query_kind,mode,seed,variant,posterior,i,j,u,nq,pq
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old');read(u,*)section
 if(section==0)then
 read(u,*)kind,outputs,rank,weighted,train_storage,query_storage,query_kind;close(u)
 allocate(x(13,4),y(13,outputs))
 do j=1,4
 do i=1,13
 x(i,j)=sin(.19_dp*i*j)
 enddo
 enddo
 do j=1,outputs
 do i=1,13
 y(i,j)=sin(.21_dp*i*j)+j
 enddo
 enddo
 if(weighted==1)w=[(1._dp+.1_dp*mod(i-1,5),i=1,13)]
 call configure()
 if(train_storage==0)then
 if(rank==0)then
 call reg%fit(x,y(:,1),w)
 else
 call reg%fit(x,y,w)
 endif
 else
 if(rank==0)then
 call reg%fit(csr_from_dense(x),y(:,1),w)
 else
 call reg%fit(csr_from_dense(x),y,w)
 endif
 endif
 select case(query_kind)
 case(0);nq=0;pq=2
 case(1);nq=5;pq=0
 case(2);nq=4;pq=5
 case(3);nq=7;pq=2
 case(4);nq=7;pq=0
 end select
 allocate(query(nq,pq));query=0
 if(query_kind==2)query=ieee_value(0._dp,ieee_quiet_nan)
 if(query_kind==3)then
 query(:,1)=ieee_value(0._dp,ieee_positive_inf);query(:,2)=ieee_value(0._dp,ieee_negative_inf)
 endif
 if(query_storage==0)then
 mean=reg%predict_multi(query);std=reg%predict_std_multi(query)
 if(outputs==1)vec=reg%predict_std(query)
 else
 if(query_kind==4)then
 stored=csr_from_arrays(7,100000000,[(1,i=1,8)],[integer::],[real(dp)::])
 else
 stored=csr_from_dense(query)
 endif
 mean=reg%predict_multi(stored);std=reg%predict_std_multi(stored)
 if(outputs==1)vec=reg%predict_std(stored)
 endif
 call require(all(std==0),'DummyRegressor uncertainty must be zero')
 write(*,'(*(i0,1x))')size(mean,1),size(mean,2),size(std,1),size(std,2)
 write(*,'(*(es25.16e3,1x))')mean,std
 if(outputs==1)write(*,'(*(es25.16e3,1x))')vec
 else
 read(u,*)mode,kind,seed,variant,posterior;close(u)
 outputs=1;call configure()
 allocate(x(18,4));do j=1,4
 do i=1,18;x(i,j)=sin(.17_dp*i*j)+.03_dp*j;enddo
 enddo
 oldy=x(:10,2)
 do i=1,18
 if(mod(i,3)==0)x(i,1)=-99
 if(mod(i,4)==0)x(i,3)=-99
 enddo
 query=x(:6,:);where(query/=-99)query=query+.13_dp
 oldx=x(:10,2:4);where(oldx==-99)oldx=0
 sparsify%func_dense_to_csr=>to_csr;sparsify%accept_sparse=.true.
 allocate(chain%steps(2));chain%steps(1)%name='csr';allocate(chain%steps(1)%model,source=sparsify)
 chain%steps(2)%name='reg'
 if(mode==1)then
 allocate(inner%steps(1));inner%steps(1)%name='leaf';allocate(inner%steps(1)%model,source=reg)
 allocate(chain%steps(2)%model,source=inner)
 else if(mode==2)then
 call reg%fit(oldx,oldy);call frozen%set_params(reg);allocate(chain%steps(2)%model,source=frozen)
 else
 allocate(chain%steps(2)%model,source=reg)
 endif
 if(mode==3)then
 call chain%fit(oldx,oldy);call frozen%set_params(chain);allocate(imputer%base_estimator,source=frozen)
 else
 allocate(imputer%base_estimator,source=chain)
 endif
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=3;imputer%tol=0
 imputer%random_state=seed;imputer%sample_posterior=posterior==1
 if(variant==1)then
 imputer%n_nearest_features=2;imputer%imputation_order='random';imputer%add_indicator=.true.
 endif
 z=imputer%fit_transform(x);a=imputer%transform(query);b=imputer%transform(query)
 write(*,'(*(i0,1x))')imputer%n_iter_,imputer%n_features_with_missing_,size(imputer%imputation_sequence_)
 write(*,'(*(es25.16e3,1x))')z,a,b
 do i=1,size(imputer%imputation_sequence_)
 write(*,'(*(i0,1x))')imputer%imputation_sequence_(i)%feat_idx-1,size(imputer%imputation_sequence_(i)%neighbor_feat_idx),imputer%imputation_sequence_(i)%neighbor_feat_idx-1
 enddo
 endif
contains
 subroutine configure()
 select case(kind)
 case(0);reg%strategy='mean'
 case(1);reg%strategy='median'
 case(2);reg%strategy='quantile';reg%quantile=.37_dp
 case(3);reg%strategy='constant';reg%constant_values=[(.4_dp*j,j=1,outputs)]
 end select
 end subroutine
 function to_csr(values)result(matrix)
 real(dp),intent(in)::values(:,:)
 type(csr_matrix)::matrix
 matrix=csr_from_dense(values)
 end function
end program
