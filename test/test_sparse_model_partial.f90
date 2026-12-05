program test_sparse_model_partial
 use sklearn_common,only:dp,require
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:sgd_regressor,sgd_classifier,perceptron,passive_aggressive_classifier,passive_aggressive_regressor
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_exceptions
 implicit none
 type(sgd_regressor)::sgdr,trained
 type(sgd_classifier)::sgdc
 type(perceptron)::perc
 type(passive_aggressive_classifier)::pac
 type(passive_aggressive_regressor)::par
 type(multinomial_nb)::nb
 type(bernoulli_nb)::bnb
 type(complement_nb)::cnb
 type(mlp_regressor)::mlpr,direct_reg
 type(mlp_classifier)::mlpc,direct_class
 type(select_from_model)::m
 type(csr_matrix)::all_x,big,z
 type(csc_matrix)::invalid
 type(feature_string)::badnames(1)
 real(dp)::a(18,4),y(18),w(18),first
 real(dp),allocatable::large_y(:),before(:)
 integer::labels(18),i,cap_calls
 do i=1,18
  a(i,:)=[real(mod(i,5),dp),real(mod(i*3,7),dp),real(mod(i*2,3),dp),real(mod(i,2),dp)]
 end do
 y=3+a(:,1)*.7_dp+a(:,2)*.2_dp;labels=mod([(i,i=1,18)],3)*7-3;w=1;w(1)=0;all_x=csr_from_dense(a)
 mlpr%hidden_layer_sizes=[3];mlpr%warm_start=.true.;mlpr%shuffle=.false.
 mlpc%hidden_layer_sizes=[3];mlpc%warm_start=.true.;mlpc%shuffle=.false.
 call exercise(sgdr,.false.,.true.);call exercise(par,.false.,.false.);call exercise(mlpr,.false.,.false.)
 call exercise(sgdc,.true.,.true.);call exercise(perc,.true.,.true.);call exercise(pac,.true.,.false.)
 call exercise(nb,.true.,.true.);call exercise(bnb,.true.,.true.);call exercise(cnb,.true.,.true.);call exercise(mlpc,.true.,.false.)
 ! Matrix and integer-matrix generic routes retain the backend's incremental network state.
 direct_reg=mlpr;direct_class=mlpc
 m=select_from_model();m%importance_getter='callback';m%importance_func=>importance
 allocate(m%estimator,source=mlpr)
 call m%partial_fit(all_x,reshape([y,y],[18,2]));call m%partial_fit(csc_from_csr(all_x),reshape([y,y],[18,2]))
 call direct_reg%partial_fit(all_x,reshape([y,y],[18,2]));call direct_reg%partial_fit(all_x,reshape([y,y],[18,2]))
 select type(fitted=>m%estimator_)
 type is(mlp_regressor)
  do i=1,size(fitted%layers_)
   call require(all(fitted%layers_(i)%weights==direct_reg%layers_(i)%weights),'joint sparse incremental MLP layer state')
   call require(all(fitted%layers_(i)%bias==direct_reg%layers_(i)%bias),'joint sparse incremental MLP bias state')
  end do
 end select
 m=select_from_model();m%importance_getter='callback';m%importance_func=>importance;allocate(m%estimator,source=mlpc)
 call m%partial_fit(all_x,reshape(mod([(i,i=1,36)],2),[18,2]),classes=[0,1])
 call m%partial_fit(csc_from_csr(all_x),reshape(mod([(i,i=1,36)],2),[18,2]))
 call direct_class%partial_fit(all_x,reshape(mod([(i,i=1,36)],2),[18,2]),classes=[0,1])
 call direct_class%partial_fit(all_x,reshape(mod([(i,i=1,36)],2),[18,2]))
 select type(fitted=>m%estimator_)
 type is(mlp_classifier)
  do i=1,size(fitted%layers_)
   call require(all(fitted%layers_(i)%weights==direct_class%layers_(i)%weights),'multilabel sparse incremental MLP layer state')
   call require(all(fitted%layers_(i)%bias==direct_class%layers_(i)%bias),'multilabel sparse incremental MLP bias state')
  end do
 end select
 call trained%fit(all_x,y);before=trained%coef_
 m=select_from_model();m%prefit=.true.;allocate(m%estimator,source=trained)
 call m%partial_fit(all_x,y,feature_names=badnames)
 call require(.not.allocated(m%feature_names_in_),'prefit partial_fit ignores feature-name metadata')
 call m%partial_fit(invalid,[real(dp)::],classes=[1,2])
 select type(fitted=>m%estimator_)
 type is(sgd_regressor);call require(all(fitted%coef_==before),'prefit ignores later invalid sparse input and fit parameters')
 end select
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 allocate(large_y(100000));large_y=0;large_y(100000)=1
 sgdr%fit_intercept=.false.;sgdr%penalty='none';m=select_from_model();allocate(m%estimator,source=sgdr)
 call m%partial_fit(big,large_y)
 select type(fitted=>m%estimator_)
 type is(sgd_regressor);first=fitted%coef_(100000)
 end select
 call m%partial_fit(big,large_y);z=m%transform(big)
 select type(fitted=>m%estimator_)
 type is(sgd_regressor);call require(fitted%t_==200001.and.fitted%coef_(100000)>first,'large sparse incremental state reused')
 end select
 call require(z%n_cols==1.and.z%nnz()==1,'large sparse partial-fit selection lifecycle')
 print *,'Sparse model partial: ten bases, batch state, format switching, cap cache, matrices, prefit, IEEE and large lifecycle: PASS'
contains
 integer function cap(x)result(k)
  type(csr_matrix),intent(in)::x
  cap_calls=cap_calls+1;k=x%n_cols/2
 end function
 subroutine importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.true.
  select type(model)
  type is(sgd_regressor);values=reshape(model%coef_,[1,size(model%coef_)])
  type is(passive_aggressive_regressor);values=reshape(model%coef_,[1,size(model%coef_)])
  type is(sgd_classifier);values=model%coef_
  type is(perceptron);values=model%coef_
  type is(passive_aggressive_classifier);values=model%coef_
  class is(multinomial_nb);values=model%feature_log_prob_
  type is(mlp_regressor);values=transpose(model%layers_(1)%weights)
  type is(mlp_classifier);values=transpose(model%layers_(1)%weights)
  end select
 end subroutine
 subroutine update(model,x,reg,cls,weights,classifier,weighted)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::reg(:),weights(:)
  integer,intent(in)::cls(:)
  logical,intent(in)::classifier,weighted
  select type(model)
  type is(sgd_regressor);call model%partial_fit(x,reg,weights)
  type is(passive_aggressive_regressor);call model%partial_fit(x,reg)
  type is(sgd_classifier);call model%partial_fit(x,cls,[-3,4,11],weights)
  type is(perceptron);call model%partial_fit(x,cls,[-3,4,11],weights)
  type is(passive_aggressive_classifier);call model%partial_fit(x,cls,[-3,4,11])
  class is(multinomial_nb);call model%partial_fit(x,cls,[-3,4,11],weights)
  type is(mlp_regressor);call model%partial_fit(x,reg)
  type is(mlp_classifier);call model%partial_fit(x,cls,[-3,4,11])
  end select
 end subroutine
 subroutine exercise(base,classifier,weighted)
  class(*),intent(in)::base
  logical,intent(in)::classifier,weighted
  class(*),allocatable::direct,prototype
  type(select_from_model)::selector
  type(csr_matrix)::batch
  type(csc_matrix)::columns
  real(dp),allocatable::expected(:,:),actual(:,:),saved(:,:)
  logical::matrix,f0(size(ieee_all)),f1(size(ieee_all))
  type(ieee_status_type)::status
  integer::j,lo,hi
  allocate(direct,source=base);allocate(prototype,source=base)
  call update(prototype,all_x,y,labels,w,classifier,weighted);call importance(prototype,saved,matrix)
  selector%importance_getter='callback';selector%importance_func=>importance;selector%max_features_csr_func=>cap
  allocate(selector%estimator,source=prototype);cap_calls=0
  do j=1,3
   lo=(j-1)*6+1;hi=j*6;batch=csr_from_dense(a(lo:hi,:));columns=csc_from_csr(batch)
   call update(direct,batch,y(lo:hi),labels(lo:hi),w(lo:hi),classifier,weighted)
   call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0)
   if(classifier)then
    if(mod(j,2)==1)then
     if(weighted)then;call selector%partial_fit(batch,labels(lo:hi),[-3,4,11],w(lo:hi))
     else;call selector%partial_fit(batch,labels(lo:hi),[-3,4,11]);end if
    else
     if(weighted)then;call selector%partial_fit(columns,labels(lo:hi),[-3,4,11],w(lo:hi))
     else;call selector%partial_fit(columns,labels(lo:hi),[-3,4,11]);end if
    end if
   else
    if(mod(j,2)==1)then
     if(weighted)then;call selector%partial_fit(batch,y(lo:hi),w(lo:hi))
     else;call selector%partial_fit(batch,y(lo:hi));end if
    else
     if(weighted)then;call selector%partial_fit(columns,y(lo:hi),w(lo:hi))
     else;call selector%partial_fit(columns,y(lo:hi));end if
    end if
   end if
   call ieee_get_flag(ieee_all,f1);call require(all(f0.eqv.f1),'incremental sparse fit preserves IEEE flags');call ieee_set_status(status)
   call importance(direct,expected,matrix);call importance(selector%estimator_,actual,matrix)
   call require(all(actual==expected),'partial_fit reuses exact direct incremental state')
  end do
  call require(cap_calls==1.and.selector%max_features_==2,'sparse feature cap called only on first batch')
  call importance(prototype,actual,matrix);call require(all(actual==saved),'incremental selector leaves fitted prototype unchanged')
 end subroutine
end program
