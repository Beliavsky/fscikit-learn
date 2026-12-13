program reference_recursive_missing_driver
 use sklearn,only:dp,rfe,rfecv,decision_tree_regressor,decision_tree_classifier,extra_tree_regressor,extra_tree_classifier, &
 random_forest_regressor,random_forest_classifier,extra_trees_regressor,extra_trees_classifier,ridge,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(rfe)::plain
 type(rfecv)::cv
 type(decision_tree_regressor)::tr
 type(decision_tree_classifier)::tc
 type(extra_tree_regressor)::er
 type(extra_tree_classifier)::ec
 type(random_forest_regressor)::fr
 type(random_forest_classifier)::fc
 type(extra_trees_regressor)::xr
 type(extra_trees_classifier)::xc
 type(ridge)::reg
 class(*),allocatable::base
 real(dp),allocatable::x(:,:),y(:),ym(:,:),w(:)
 integer,allocatable::labels(:)
 integer::k,kind,n,p,i,input,output
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,kind
 allocate(x(n,p),y(n),ym(n,2),w(n),labels(n))
 do i=1,n;read(input,*)x(i,:),y(i),ym(i,2),labels(i),w(i);enddo
 ym(:,1)=y;close(input)
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 tr%max_depth=4;tr%random_state=7;tc%max_depth=4;tc%random_state=7
 er%max_depth=4;er%random_state=7;ec%max_depth=4;ec%random_state=7
 fr%max_depth=4;fr%random_state=7;fr%n_estimators=3
 fc%max_depth=4;fc%random_state=7;fc%n_estimators=3
 xr%max_depth=4;xr%random_state=7;xr%n_estimators=3
 xc%max_depth=4;xc%random_state=7;xc%n_estimators=3
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 select case(k)
 case(1);allocate(base,source=tr)
 case(2);allocate(base,source=tc)
 case(3);allocate(base,source=er)
 case(4);allocate(base,source=ec)
 case(5);allocate(base,source=fr)
 case(6);allocate(base,source=fc)
 case(7);allocate(base,source=xr)
 case(8);allocate(base,source=xc)
 case(9);allocate(base,source=reg)
 end select
 if(kind==1)then
  plain%n_features_to_select=2;call evaluate(plain)
 else
  cv%cv=3;cv%scoring='neg_mean_squared_error';call evaluate(cv)
 endif
 close(output)
 contains
 subroutine emit(name,a)
 character(*),intent(in)::name
 real(dp),intent(in)::a(:)
 write(output,'(a,*(1x,es25.16e3))')name,a
 end subroutine
 subroutine evaluate(model)
 class(rfe),intent(inout)::model
 real(dp),allocatable::z(:,:),pred(:,:),q(:,:)
 type(csr_matrix)::selected
 type(csc_matrix)::restored
 if(k==9)then
  call model%fit(x,ym,base,sample_weight=w)
  pred=model%predict_matrix(x)
  call emit('predict',reshape(pred,[size(pred)]))
  call emit('score',[model%score(x,ym,w)])
 else if(mod(k,2)==0)then
  call model%fit(x,labels,base,sample_weight=w)
  call emit('predict',real(model%predict_classes(x),dp))
  call emit('score',[model%score(x,labels,w)])
 else
  call model%fit(x,y,base,sample_weight=w)
  call emit('predict',model%predict(x))
  call emit('score',[model%score(x,y,w)])
 endif
 call emit('support',real(merge(1,0,model%support_),dp))
 call emit('ranking',real(model%ranking_,dp))
 z=model%transform(x);call emit('transform',reshape(z,[size(z)]))
 if(k/=9)then
  q=x;q(1,1)=ieee_value(0._dp,ieee_positive_inf);q(2,2)=ieee_value(0._dp,ieee_quiet_nan)
  z=model%transform(q);call emit('nonfinite_dense',reshape(z,[size(z)]))
  selected=model%transform(csr_from_dense(q));z=selected%to_dense();call emit('nonfinite_csr',reshape(z,[size(z)]))
  selected=model%transform(csc_from_csr(csr_from_dense(q)));z=selected%to_dense();call emit('nonfinite_csc',reshape(z,[size(z)]))
  restored=model%inverse_transform(selected);z=restored%to_dense();call emit('inverse_csr',reshape(z,[size(z)]))
 endif
 select type(model)
 class is(rfecv)
 call emit('cv_mean',model%cv_results_%mean_test_score)
 call emit('cv_std',model%cv_results_%std_test_score)
 call emit('cv_counts',real(model%cv_results_%n_features,dp))
 end select
 end subroutine
end program
