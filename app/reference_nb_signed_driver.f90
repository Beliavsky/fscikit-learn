program reference_nb_signed_driver
  use sklearn_common,only:dp,require
  use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
  use sklearn_sparse,only:csr_matrix
  implicit none
  class(multinomial_nb),allocatable::model
  type(csr_matrix)::x,q,saved
  real(dp),allocatable::weights(:),before(:),dense(:,:),qw(:),prior(:),alpha(:)
  integer,allocatable::y(:),qy(:),classes(:)
  integer::cases,c,kind,k,p,stages,s,op,rep,fitprior,norm,binarize,fixed,vector
  real(dp)::smoothing,threshold
  read(*,*)cases
  do c=1,cases
    read(*,*)kind,k,p,stages,smoothing,fitprior,norm,binarize,threshold,fixed,vector
    select case(kind)
    case(0);allocate(multinomial_nb::model)
    case(1);allocate(bernoulli_nb::model)
    case(2);allocate(complement_nb::model)
    end select
    allocate(classes(k));read(*,*)classes
    model%alpha=smoothing;model%fit_prior=fitprior/=0
    if(fixed/=0)then
      allocate(prior(k));read(*,*)prior;model%class_prior=prior;deallocate(prior)
    end if
    if(vector/=0)then
      allocate(alpha(p));read(*,*)alpha;model%alpha_per_feature=alpha;deallocate(alpha)
    end if
    select type(model)
    type is(bernoulli_nb);model%binarize=binarize/=0;model%binarize_threshold=threshold
    type is(complement_nb);model%norm=norm/=0
    end select
    call read_csr(q);allocate(qy(q%n_rows),qw(q%n_rows));read(*,*)qy;read(*,*)qw
    do s=1,stages
      read(*,*)op,rep;call read_csr(x)
      allocate(y(x%n_rows),weights(x%n_rows));read(*,*)y;read(*,*)weights
      saved=x;before=weights
      if(rep==0)then
        dense=x%to_dense()
        if(op==0)then
          call model%fit(dense,y,weights)
        else
          call model%partial_fit(dense,y,classes,weights)
        end if
        call require(all(dense==x%to_dense()),'signed NB dense input changed')
      else
        if(op==0)then
          call model%fit(x,y,weights)
        else
          call model%partial_fit(x,y,classes,weights)
        end if
      end if
      print *,'BEGIN',c,s
      call emit('classes',real(model%classes_,dp))
      call matrix('feature_count',model%feature_count_);call emit('class_count',model%class_count_)
      call matrix('feature_log_prob',model%feature_log_prob_);call emit('class_log_prior',model%class_log_prior_)
      call matrix('joint',model%joint_log_likelihood(q));call matrix('logp',model%predict_log_proba(q))
      call matrix('proba',model%predict_proba(q));call emit('predict',real(model%predict(q),dp))
      call emit('score',[model%score(q,qy,qw)])
      dense=q%to_dense()
      call matrix('dense_joint',model%joint_log_likelihood(dense));call matrix('dense_logp',model%predict_log_proba(dense))
      call matrix('dense_proba',model%predict_proba(dense));call emit('dense_predict',real(model%predict(dense),dp))
      call emit('dense_score',[model%score(dense,qy,qw)])
      call emit('features',[real(model%n_features_in_,dp)])
      select type(model)
      type is(complement_nb);call emit('feature_all',model%feature_all_)
      end select
      print *,'END'
      call require(all(weights==before),'signed NB sample weights changed')
      call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and.all(x%indptr==saved%indptr), &
        'signed NB CSR input changed')
      deallocate(y,weights)
    end do
    deallocate(model,classes,qy,qw)
  end do
contains
  subroutine read_csr(a)
    type(csr_matrix),intent(out)::a
    integer::nnz
    read(*,*)a%n_rows,a%n_cols,nnz
    allocate(a%indptr(a%n_rows+1),a%indices(nnz),a%data(nnz))
    read(*,*)a%indptr;read(*,*)a%indices;read(*,*)a%data
  end subroutine
  subroutine emit(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:)
    print *,name,size(values)
    write(*,'(*(es26.17e3,1x))')values
  end subroutine
  subroutine matrix(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:,:)
    call emit(name,reshape(values,[size(values)]))
  end subroutine
end program
