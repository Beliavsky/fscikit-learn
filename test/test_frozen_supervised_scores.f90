program test_frozen_supervised_scores
 use sklearn,only:dp,frozen_estimator,ridge,decision_tree_classifier,csr_from_dense,pipeline,standard_scaler
 use sklearn_common,only:require
 implicit none
 type(ridge),target::reg
 type(decision_tree_classifier),target::tree
 type(frozen_estimator)::frozen
 type(pipeline),target::chain
 type(standard_scaler)::scale
 integer,allocatable::pred(:,:)
 real(dp)::x(24,3),y(24,2),w(24),value
 integer::i,j,labels(24,2)
 character(32)::mode
 do i=1,24
 do j=1,3;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
 enddo
 y(:,1)=3*x(:,2)-x(:,3);y(:,2)=x(:,1)+2*x(:,3);w=[(1+mod(i,7)*.2_dp,i=1,24)]
 labels(:,1)=merge(0,1,y(:,1)>0);labels(:,2)=merge(0,1,y(:,2)>0)
 reg%alpha=.0001_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 call get_command_argument(1,mode)
 if(trim(mode)=='center')then
  allocate(chain%steps(2));chain%steps(1)%name='scale';chain%steps(2)%name='reg'
  allocate(chain%steps(1)%model,source=scale);allocate(chain%steps(2)%model,source=reg)
  call chain%fit(x,y);call frozen%set_params(chain);value=frozen%score(csr_from_dense(x),y,w)
  error stop 'centering CSR input was silently accepted'
 endif
 if(any(trim(mode)==[character(32)::'class','multiclass','continuous','length','weights']))then
  if(trim(mode)=='multiclass')labels(:,2)=2*labels(:,2)
  tree%max_depth=4;tree%random_state=7;call tree%fit(x,labels,sample_weight=w);call frozen%set_params(tree)
  select case(trim(mode))
  case('continuous');value=frozen%score(csr_from_dense(x),real(labels,dp)+.25_dp,w);error stop 'continuous classification truth accepted'
  case('length');value=frozen%score(csr_from_dense(x),labels(:23,:),w(:23));error stop 'wrong target length accepted'
  case('weights');value=frozen%score(csr_from_dense(x),labels,w(:23));error stop 'wrong weight length accepted'
  end select
  value=frozen%score(x,labels,w)
  if(trim(mode)=='multiclass')error stop 'multiclass multioutput score accepted'
  pred=frozen%predict_class_matrix(csr_from_dense(x));call require(all(pred==labels),'readonly CSR class matrix prediction')
  call require(value>.9_dp,'frozen multioutput subset accuracy')
 else
  call reg%fit(x,y,w);call frozen%set_params(reg);value=frozen%score(csr_from_dense(x),y,w)
  call require(value>.99_dp,'frozen CSR score must use supervised truth')
 endif
 print *,'frozen supervised score contracts passed'
end program
