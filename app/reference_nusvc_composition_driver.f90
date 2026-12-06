program reference_nusvc_composition_driver
 use sklearn_common,only:dp
 use sklearn_svm,only:svc,nu_svc
 use sklearn_base_dispatch,only:train_classifier,base_fitted,base_proba,probabilities,decisions
 use sklearn_voting,only:voting_classifier,voting_estimator
 use sklearn_calibrated_classifier,only:calibrated_classifier_cv
 use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier,output_code_classifier
 use sklearn_sparse,only:csr_from_dense
 use sklearn_search,only:grid_search_cv,param
 implicit none
 class(*),allocatable::prototype,second
 type(voting_estimator)::heads(2)
 type(voting_classifier)::vote
 type(calibrated_classifier_cv)::calibration
 type(one_vs_rest_classifier)::ovr
 type(one_vs_one_classifier)::ovo
 type(output_code_classifier)::code
 type(grid_search_cv)::search
 real(dp),allocatable::x(:,:),q(:,:),w(:),p(:,:),aux(:),matrix(:,:),before(:,:),after(:,:)
 integer,allocatable::y(:),prediction(:),classes(:)
 integer::u,v,cases,id,n,nq,k,kind,family,weighted,method,ensemble,prefit,shape,probability,trained,sparse,i
 logical::was_fitted,unchanged
 character(512)::input_file,output_file
 call get_command_argument(1,input_file);call get_command_argument(2,output_file)
 open(newunit=u,file=trim(input_file),status='old');open(newunit=v,file=trim(output_file),status='replace')
 read(u,*)cases
 do id=1,cases
  read(u,*)n,nq,k,kind,family,weighted,method,ensemble,prefit,shape,probability,trained,sparse
  allocate(x(n,3),q(nq,3),y(n),w(n));read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q
  call make_base(prototype,family,probability,shape,kind,.false.)
  if(trained==1.or.prefit==1)then
   if(weighted==1)then
    call train_classifier(prototype,x,y,w)
   else
    call train_classifier(prototype,x,y)
   end if
  end if
  was_fitted=base_fitted(prototype)
  if(was_fitted)then
   if(base_proba(prototype))then
    before=probabilities(prototype,q)
   else
    before=decisions(prototype,q)
   end if
  end if
  allocate(p(nq,k));p=0;aux=[real(dp)::]
  select case(kind)
  case(0,1)
   heads(1)%name='a';heads(2)%name='b';allocate(heads(1)%estimator,source=prototype)
   call make_base(second,family,probability,shape,kind,.true.);allocate(heads(2)%estimator,source=second)
   vote=voting_classifier();vote%weights=[1._dp,2._dp];if(kind==1)vote%voting='soft'
   if(weighted==1)then
    call vote%fit(x,y,heads,w)
   else
    call vote%fit(x,y,heads)
   end if
   classes=vote%classes_;prediction=vote%predict(q);matrix=vote%transform(q);aux=reshape(matrix,[size(matrix)])
   if(kind==1)p=vote%predict_proba(q)
   deallocate(heads(1)%estimator,heads(2)%estimator,second)
  case(2)
   calibration=calibrated_classifier_cv();calibration%cv=3;calibration%ensemble=ensemble==1;calibration%prefit=prefit==1
   if(method==1)calibration%method='isotonic'
   if(weighted==1)then
    call calibration%fit(x,y,prototype,w)
   else
    call calibration%fit(x,y,prototype)
   end if
   classes=calibration%classes_;prediction=calibration%predict(q);p=calibration%predict_proba(q)
   aux=real([size(calibration%calibrated_classifiers_),size(calibration%calibrated_classifiers_(1)%calibrators_)],dp)
  case(3)
   if(sparse==1)then
    if(weighted==1)then
     call ovr%fit(csr_from_dense(x),y,prototype,w)
    else
     call ovr%fit(csr_from_dense(x),y,prototype)
    end if
    prediction=ovr%predict(csr_from_dense(q));matrix=ovr%decision_function(csr_from_dense(q))
    if(probability==1)p=ovr%predict_proba(csr_from_dense(q))
   else
    if(weighted==1)then
     call ovr%fit(x,y,prototype,w)
    else
     call ovr%fit(x,y,prototype)
    end if
    prediction=ovr%predict(q);matrix=ovr%decision_function(q)
    if(probability==1)p=ovr%predict_proba(q)
   end if
   classes=ovr%classes_;aux=reshape(matrix,[size(matrix)])
  case(4)
   if(sparse==1)then
    if(weighted==1)then
     call ovo%fit(csr_from_dense(x),y,prototype,w)
    else
     call ovo%fit(csr_from_dense(x),y,prototype)
    end if
    prediction=ovo%predict(csr_from_dense(q));matrix=ovo%decision_function(csr_from_dense(q))
   else
    if(weighted==1)then
     call ovo%fit(x,y,prototype,w)
    else
     call ovo%fit(x,y,prototype)
    end if
    prediction=ovo%predict(q);matrix=ovo%decision_function(q)
   end if
   classes=ovo%classes_;aux=reshape(matrix,[size(matrix)])
  case(5)
   code=output_code_classifier();code%code_size=1.5_dp;code%random_state=7
   if(sparse==1)then
    if(weighted==1)then
     call code%fit(csr_from_dense(x),y,prototype,w)
    else
     call code%fit(csr_from_dense(x),y,prototype)
    end if
    prediction=code%predict(csr_from_dense(q))
   else
    if(weighted==1)then
     call code%fit(x,y,prototype,w)
    else
     call code%fit(x,y,prototype)
    end if
    prediction=code%predict(q)
   end if
   classes=code%classes_;aux=reshape(code%code_book_,[size(code%code_book_)])
  case(6)
   search=grid_search_cv();allocate(search%estimator,source=prototype);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   if(family==0)then
    search%param_grid(1)%axes(1)%name='gamma';search%param_grid(1)%axes(1)%values=[param('auto'),param('scale')]
    search%param_grid(1)%axes(2)%name='nu';search%param_grid(1)%axes(2)%values=[param(.1_dp),param(.25_dp)]
   else
    search%param_grid(1)%axes(1)%name='C';search%param_grid(1)%axes(1)%values=[param(.7_dp),param(1.3_dp)]
    search%param_grid(1)%axes(2)%name='gamma_rule';search%param_grid(1)%axes(2)%values=[param('auto'),param('scale')]
   end if
   search%cv=3;search%scoring='accuracy'
   if(weighted==1)then
    call search%fit(x,y,w)
   else
    call search%fit(x,y)
   end if
   classes=search%classes_;prediction=search%predict_class(q);p=search%predict_proba(q)
   aux=[real(search%best_index_-1,dp),search%best_score_,search%cv_results_%mean_test_score(:,1),search%cv_results_%std_test_score(:,1),real(search%cv_results_%rank_test_score(:,1),dp)]
  end select
  unchanged=base_fitted(prototype).eqv.was_fitted
  if(was_fitted)then
   if(base_proba(prototype))then
    after=probabilities(prototype,q)
   else
    after=decisions(prototype,q)
   end if
   unchanged=unchanged.and.all(before==after)
  end if
  write(v,*)id,merge(1,0,unchanged),size(aux)
  write(v,*)classes;write(v,*)prediction;write(v,*)p;write(v,*)aux
  deallocate(x,q,y,w,p,prototype)
 end do
 close(u);close(v)
contains
 subroutine make_base(model,family,probability,shape,kind,second)
  class(*),allocatable,intent(out)::model
  integer,intent(in)::family,probability,shape,kind
  logical,intent(in)::second
  type(nu_svc)::nu
  type(svc)::ordinary
  if(family==0)then
   nu%nu=.15_dp;if(second)nu%nu=.1_dp
   nu%gamma=.4_dp;nu%probability=probability==1;nu%random_state=17;nu%tol=1.e-6_dp;nu%max_iter=10000
   if(second)nu%random_state=29
   if(kind==6)nu%gamma=-1
   if(shape==1)nu%decision_function_shape='ovo'
   if(kind==2.and.shape==1)nu%break_ties=.true.
   allocate(model,source=nu)
  else
   ordinary%c=1.3_dp;if(second)ordinary%c=.7_dp
   ordinary%gamma=.4_dp;ordinary%probability=probability==1;ordinary%random_state=17;ordinary%tol=1.e-6_dp;ordinary%max_iter=10000
   if(second)ordinary%random_state=29
   if(kind==6)ordinary%gamma=-1
   if(shape==1)ordinary%decision_function_shape='ovo'
   if(kind==2.and.shape==1)ordinary%break_ties=.true.
   allocate(model,source=ordinary)
  end if
 end subroutine
end program
